import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
import equinox as eqx
import equinox.nn as nn
from jaxtyping import PyTree
from typing import Callable

from .policy import CTRNN, CTRNNPolicy

class PerceptionModel(eqx.Module):
    # ------------------------------------------------------------------
    convnet: nn.Conv2d
    activation_fn: Callable
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels, mix_channels: bool=False, 
                 activation_fn: Callable|str="relu", *, key: jax.Array):

        self.convnet = nn.Conv2d(in_channels=channels, 
                                 out_channels=perception_channels, 
                                 kernel_size=3, 
                                 stride=1, 
                                 padding="SAME", 
                                 groups=1 if mix_channels else channels, 
                                 key=key)
        self.activation_fn = getattr(jnn, activation_fn) if isinstance(activation_fn, str) else activation_fn
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array):
        return self.activation_fn(self.convnet(X))

class UpdateModel(eqx.Module):
    # ------------------------------------------------------------------
    layers: list[nn.Conv2d]
    activation_fn: Callable
    final_activation_fn: Callable
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, nb_layers: int, 
                 activation_fn: Callable|str="tanh", final_activation_fn: Callable|str="identity",
                 *, key: jax.Array):
        keys = jr.split(key, nb_layers)
        sizes = [perception_channels] + [channels]*nb_layers
        self.layers = [
            nn.Conv2d(sizes[i], sizes[i+1], 1, 1,  key=keys[i])
            for i in range(nb_layers)
        ]
        self.activation_fn = getattr(jnn, activation_fn) if isinstance(activation_fn, str) else activation_fn
        if final_activation_fn=="identity":
            self.final_activation_fn = lambda x: x
        else:
            self.final_activation_fn = getattr(jnn, final_activation_fn) if isinstance(final_activation_fn, str) else final_activation_fn
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, P: jax.Array, key: jax.Array|None=None):
        y = P
        for layer in self.layers:
            y = self.activation_fn(layer(y))
        return X + 0.1 * self.final_activation_fn(y)

class GRNUpdateModel(eqx.Module):
    # ------------------------------------------------------------------
    Wx: nn.Linear
    Wy: nn.Linear
    log_alphas: jax.Array
    log_taus: jax.Array
    biases: jax.Array
    sigma: jax.Array|float
    sigma_is_parameter: bool
    dt: float
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, sigma: float, sigma_is_parameter: bool=False, dt: float=0.03, *, key: jax.Array):
        k1, k2, k3, k4, k5 = jr.split(key, 5)
        self.Wx = nn.Linear(channels, channels, use_bias=False, key=k1)
        self.Wy = nn.Linear(perception_channels, channels, use_bias=False, key=k2)
        self.log_alphas = jnp.log(jr.uniform(k3, (channels,), minval=1e-5, maxval=2.0))
        self.log_taus = jnp.log(jr.uniform(k4, (channels,), minval=1e-5, maxval=2.0))
        self.biases = jr.normal(k5, (channels,))
        if sigma_is_parameter:
            self.sigma = sigma
        else:
            self.sigma = jnp.log(jnp.asarray(sigma))
        self.sigma_is_parameter = sigma_is_parameter
        self.dt = dt
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, P: jax.Array, key: jax.Array):
        alphas = jnp.exp(self.log_alphas)
        taus = jnp.exp(self.log_taus)
        x = jax.vmap(jax.vmap(self.Wx, in_axes=-1), in_axes=-1)(X)
        y = jax.vmap(jax.vmap(self.Wy, in_axes=-1), in_axes=-1)(P)
        if self.sigma_is_parameter:
            sigma = jnp.exp(self.sigma)
        else:
            sigma = self.sigma
        dX = -alphas[:,None,None]*X + jnn.sigmoid(x + y + self.biases) + jr.normal(key, (X.shape))*sigma
        X = jnp.clip(X + self.dt * (1/taus[:, None, None]) * dX, 0., 1.)
        return X


class NCA(eqx.Module):
    # ------------------------------------------------------------------
    update_model: UpdateModel
    perception_model: PerceptionModel
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, update_layers: int=2, 
                 update_kws: dict={}, perception_kws: dict={}, *, key: jax.Array):
        key_update, key_perception = jr.split(key)
        self.update_model = UpdateModel(channels, perception_channels, update_layers, 
                                        key=key_update, **update_kws)
        self.perception_model = PerceptionModel(channels, perception_channels, 
                                                 key=key_perception, **perception_kws)
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, key: jax.Array):
        P = self.perception_model(X)
        X = self.update_model(X, P, key)
        return X

class NeuronNCAState(CTRNN):
    s: jax.Array

class NeuronNCA(CTRNNPolicy):
    # ------------------------------------------------------------------
    nca: NCA
    wiring_rules: jax.Array
    dev_steps: int
    size: int
    synapse_channels: int
    channels: int
    alpha: float
    # ------------------------------------------------------------------
    def __init__(self, size: int, synapse_channels: int, extra_channels: int, perception_channels: int,
                 update_layers: int, dev_steps: int, nb_wiring_rules, update_kws: dict={}, 
                 perception_kws: dict={}, ctrnn_dt: float=0.03, ctrnn_T: float=1.0, 
                 ctrnn_activation: Callable|str="tanh", alpha: float=0.1, *, key: jax.Array):
        super().__init__(ctrnn_dt, ctrnn_T, ctrnn_activation)
        channels = synapse_channels + extra_channels + 3; assert channels > 4
        key_nca, key_rules = jr.split(key)
        self.nca = NCA(channels, perception_channels, update_layers, update_kws, perception_kws, key=key_nca)
        self.wiring_rules = jr.normal(key_rules, (nb_wiring_rules, synapse_channels, synapse_channels)) * 0.1
        # ---
        self.dev_steps = dev_steps
        self.size = size
        self.channels = channels
        self.synapse_channels = synapse_channels
        self.alpha = alpha
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> NeuronNCAState:

        x_axis = jnp.linspace(0, 1, self.size)[None, None].repeat(self.size, 1)
        y_axis = jnp.linspace(0, 1, self.size)[None, :, None].repeat(self.size, 2)
        X_init = jnp.concatenate([
            x_axis,
            y_axis,
            jnp.abs(x_axis * 2. - 1.),
            jnp.abs(y_axis * 2. - 1.),
            jnp.zeros((self.channels-4, self.size, self.size))
        ], axis=0)

        def _step(X, key):
            X = self.nca(X, key)
            return X, None

        X_final, _ = jax.lax.scan(_step, X_init, jr.split(key, self.dev_steps))
        synapse_channels, other_channels = X_final[:self.synapse_channels], X_final[self.synapse_channels:]
        def _compute_rule(X, O):
            return X @ O @ X.T
        W_rules = jax.vmap(_compute_rule, in_axes=(None,0))(synapse_channels.reshape(self.synapse_channels, -1).T, self.wiring_rules)
        W = jnp.sum(W_rules, axis=0)
        bias = other_channels[0].reshape(-1)
        tau = jnp.clip(jnn.sigmoid(other_channels[1]).reshape(-1), 0.03, 1.0)
        mask = other_channels[2].reshape(-1) > self.alpha 
        W = W*mask[None]*mask[:,None]
        return NeuronNCAState(v=jnp.zeros_like(tau), W=W, tau=tau, gain=jnp.ones_like(tau), b=bias, mask=mask, s=X_final.reshape(X_final.shape[0], -1).T)





