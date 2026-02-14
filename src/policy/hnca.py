from dataclasses import KW_ONLY
from .policy import CTRNNPolicy, CTRNN

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
import equinox as eqx
import equinox.nn as nn
from typing import Callable
from jax.flatten_util import ravel_pytree

class PerceptionModel(eqx.Module):
    # ------------------------------------------------------------------
    convnet: nn.Conv2d
    activation_fn: Callable
    out_channels: int
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels, mix_channels: bool=False, 
                 activation_fn: Callable|str="relu", *, key: jax.Array):

        out_channels = perception_channels if mix_channels else perception_channels*channels
        groups = 1 if mix_channels else channels
        self.convnet = nn.Conv2d(in_channels=channels, 
                                 out_channels=out_channels,
                                 kernel_size=3, 
                                 stride=1, 
                                 padding="SAME", 
                                 groups=groups, 
                                 key=key)

        self.activation_fn = getattr(jnn, activation_fn) if isinstance(activation_fn, str) else activation_fn
        self.out_channels = out_channels
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array):
        return self.activation_fn(self.convnet(X))

class NCAUpdateModel(eqx.Module):
    # ------------------------------------------------------------------
    layers: list[nn.Conv2d]
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, depth: int=2, width: int=64, *, key: jax.Array):
        sizes = [perception_channels]+ [width]*depth + [channels]
        layers = []
        keys = jr.split(key, depth+1)
        for i in range(len(sizes)-1):
            layers.append(
                nn.Conv2d(sizes[i], sizes[i+1], kernel_size=1, stride=1, key=keys[i])
            )
        self.layers = layers
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, P: jax.Array, key: jax.Array)->jax.Array:
        U = P
        for layer in self.layers:
            U = jnn.relu(layer(P))
        return X + U * 0.1



class GRNUpdateModel(eqx.Module):
    # ------------------------------------------------------------------
    Wx: nn.Linear
    Wy: nn.Linear
    logtaus: jax.Array
    logalphas: jax.Array
    biases: jax.Array
    sigma: float
    dt: float
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, sigma: float, dt: float=.01, *, key: jax.Array):
        ktau, kalpha, kbias, kwx, kwy = jr.split(key, 5)

        self.logtaus = jr.normal(ktau, (channels,))
        self.logalphas = jr.normal(kalpha, (channels,))
        self.biases = jr.normal(kbias, (channels,))
        self.Wx = nn.Linear(channels, channels, use_bias=False, key=kwx)
        self.Wy = nn.Linear(perception_channels, channels, use_bias=False, key=kwy)
        self.sigma = sigma
        self.dt = dt
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, P: jax.Array, key: jax.Array):
        
        xin = jax.vmap(jax.vmap(self.Wx, in_axes=-1, out_axes=-1), in_axes=-1, out_axes=-1)(X)
        yin = jax.vmap(jax.vmap(self.Wy, in_axes=-1, out_axes=-1), in_axes=-1, out_axes=-1)(P)
        eps = jr.normal(key, X.shape) * self.sigma
        dX = jnp.exp(self.logalphas)[:,None,None]*-X + jnn.sigmoid(xin+yin+self.biases[:,None,None]) + eps
        X = X + self.dt * (1/jnp.exp(self.logtaus[:,None,None])) * dX
        return X 



class NCA(eqx.Module):
    # ------------------------------------------------------------------
    update_model: GRNUpdateModel|NCAUpdateModel
    perception_model: PerceptionModel
    # ------------------------------------------------------------------
    def __init__(self, channels: int, perception_channels: int, update_model: str="grn",
                 update_kws: dict={}, perception_kws: dict={}, *, key: jax.Array):
        key_update, key_perception = jr.split(key)
        self.perception_model = PerceptionModel(channels, perception_channels, 
                                                 key=key_perception, **perception_kws)
        if update_model=="grn":
            self.update_model = GRNUpdateModel(channels, self.perception_model.out_channels, 
                                               key=key_update, **update_kws)
        elif update_model=="nca":
            self.update_model = NCAUpdateModel(channels, self.perception_model.out_channels,
                                               key=key_update, **update_kws)
    # ------------------------------------------------------------------
    def __call__(self, X: jax.Array, key: jax.Array):
        P = self.perception_model(X)
        X = self.update_model(X, P, key)
        return X


class NeuronNCA(CTRNNPolicy):
    # ------------------------------------------------------------------
    nca: NCA
    wiring_rules: jax.Array
    dev_steps: int
    size: int
    synapse_channels: int
    total_channels: int
    channel_partitioner: Callable
    # ------------------------------------------------------------------
    def __init__(self, size: int, synapse_channels: int, extra_channels: int, perception_channels: int,
                 dev_steps: int, nb_wiring_rules, update_model: str="grn", update_kws: dict={}, 
                 perception_kws: dict={}, ctrnn_dt: float=0.03, ctrnn_T: float=1.0, 
                 ctrnn_activation: Callable|str="tanh", *, key: jax.Array):
        super().__init__(ctrnn_dt, ctrnn_T, ctrnn_activation)

        channels = {"synapse": jnp.zeros(synapse_channels), 
                    "logtau": jnp.zeros(()),
                    "bias": jnp.zeros(()),
                    "other": jnp.zeros((extra_channels,))}
        flattened_channels, self.channel_partitioner = ravel_pytree(channels)
        total_channels = len(flattened_channels)

        key_nca, key_rules = jr.split(key)
        self.nca = NCA(total_channels, perception_channels, update_model, update_kws, perception_kws, key=key_nca)
        self.wiring_rules = jr.normal(key_rules, (nb_wiring_rules, synapse_channels, synapse_channels)) * 0.1
        # ---
        self.dev_steps = dev_steps
        self.size = size
        self.total_channels = total_channels
        self.synapse_channels = synapse_channels
        # ---
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos=None) -> CTRNN:
        x_axis = jnp.linspace(0, 1, self.size)[None, None].repeat(self.size, 1)
        y_axis = jnp.linspace(0, 1, self.size)[None, :, None].repeat(self.size, 2)
        X_init = jnp.concatenate([
            jnp.zeros((self.total_channels-4, self.size, self.size)),
            x_axis,
            y_axis,
            jnp.abs(x_axis * 2. - 1.),
            jnp.abs(y_axis * 2. - 1.)
        ], axis=0)

        def _step(X, key):
            X = X + self.nca(X, key)
            return X, None

        X_final, _ = jax.lax.scan(_step, X_init, jr.split(key, self.dev_steps))
        channels = jax.vmap(self.channel_partitioner)(X_final.reshape(-1, self.size**2).T)
        def _compute_rule(X, O):
            return X @ O @ X.T
        W_rules = jax.vmap(_compute_rule, in_axes=(None,0))(channels["synapse"].reshape(self.synapse_channels, -1).T, self.wiring_rules)
        W = jnp.sum(W_rules, axis=0)
        bias = channels["bias"]*5. - 2.5
        tau = channels["logtau"]*2. + 1e-5

        return CTRNN(v=jnp.zeros_like(tau), W=W, tau=tau, gain=jnp.ones_like(tau), b=bias, mask=jnp.ones_like(tau))
    # ------------------------------------------------------------------

class HyperNCA(CTRNNPolicy):
    # ------------------------------------------------------------------
    nca: NCA
    dev_steps: int
    size: int
    total_channels: int
    # ------------------------------------------------------------------
    def __init__(self, size: int, channels: int, perception_channels: int, dev_steps: int, 
                 update_model: str="nca", update_kws: dict={}, 
                 perception_kws: dict={}, ctrnn_dt: float=0.03, ctrnn_T: float=1.0, 
                 ctrnn_activation: Callable|str="tanh", *, key: jax.Array):
        super().__init__(ctrnn_dt, ctrnn_T, ctrnn_activation)

        flattened_channels, self.channel_partitioner = ravel_pytree(channels)
        total_channels = len(flattened_channels)

        key_nca, key_rules = jr.split(key)
        self.nca = NCA(total_channels, perception_channels, update_model, update_kws, perception_kws, key=key_nca)
        # ---
        self.dev_steps = dev_steps
        self.size = size
        self.total_channels = total_channels
        # ---
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos=None) -> CTRNN:
        x_axis = jnp.linspace(0, 1, self.size)[None, None].repeat(self.size, 1)
        y_axis = jnp.linspace(0, 1, self.size)[None, :, None].repeat(self.size, 2)
        X_init = jnp.concatenate([
            jnp.zeros((self.total_channels-4, self.size, self.size)),
            x_axis,
            y_axis,
            jnp.abs(x_axis * 2. - 1.),
            jnp.abs(y_axis * 2. - 1.)
        ], axis=0)

        def _step(X, key):
            X = X + self.nca(X, key)
            return X, None

        X_final, _ = jax.lax.scan(_step, X_init, jr.split(key, self.dev_steps))
        channels = jax.vmap(self.channel_partitioner)(X_final.reshape(-1, self.size**2).T)
        def _compute_rule(X, O):
            return X @ O @ X.T
        W_rules = jax.vmap(_compute_rule, in_axes=(None,0))(channels["synapse"].reshape(self.synapse_channels, -1).T, self.wiring_rules)
        W = jnp.sum(W_rules, axis=0)
        bias = channels["bias"]*5. - 2.5
        tau = channels["logtau"]*2. + 1e-5

        return CTRNN(v=jnp.zeros_like(tau), W=W, tau=tau, gain=jnp.ones_like(tau), b=bias, mask=jnp.ones_like(tau))
    # ------------------------------------------------------------------



        

