from .core import *

import jax.numpy as jnp
import jax.random as jr
from functools import partial

def continuous_entropy(x, vmin, vmax, eps=1e-8, num_bins=30, mask=None):
    x = jnp.ravel(x)
    if mask is not None:
        mask = jnp.ravel(mask)
        x = jnp.where(mask, x, jnp.nan)
    bin_edges = jnp.linspace(vmin, vmax, num_bins + 1)
    hist, _ = jnp.histogram(x, bins=bin_edges, density=False, )
    total = jnp.sum(hist)
    p = hist / (total + eps)
    p = p + eps
    entropy = -jnp.sum(p * jnp.log(p))
    max_entropy = jnp.log(num_bins)
    norm_entropy = entropy / (max_entropy + eps)
    return norm_entropy

METRICS = {
    "zero":          lambda net, key: jnp.zeros(()),
    "uniform":       lambda net, key: jr.uniform(key),
    "size":          lambda net, key: net.mask.sum() / net.mask.shape[0],
    "density":       lambda net, key: jnp.mean((net.W*(net.mask[None]*net.mask[:,None])) != 0.0),
    "left_neurons":  lambda net, key: jnp.sum(net.x[:,0]*net.mask<-0.5) / net.mask.shape[0],
    "right_neurons": lambda net, key: jnp.sum(net.x[:,0]*net.mask>0.5) / net.mask.shape[0],
    "wl2":           lambda net, key: jnp.sum(net.W**2),
    "wl1":           lambda net, key: jnp.sum((net.W**2) > 0.0),
    "wstd":          lambda net, key: jnp.std(net.W.reshape(-1),),
    "diversity":     lambda net, key: jnp.mean(
        jax.vmap(partial(continuous_entropy, mask=net.mask, vmin=0.0, vmax=1.0), in_axes=1)(net.s)
    )
}

class TopologyTask(Task):
    # ---
    def __init__(self, prms_to_policy, fitness_metric: str, description_metrics: list[str]=["left_neurons","right_neurons"]):
        super().__init__(prms_to_policy)
        self.description_fn = lambda net, key: jnp.asarray([METRICS[m](net, k) for m, k in zip(description_metrics, jr.split(key,len(description_metrics)))])
        self.fitness_fn = METRICS[fitness_metric]
    # ---
    def eval(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree):
        key_init, key_metrics, key_fit = jr.split(key, 3)
        policy = self.prms_to_policy(policy_prms)
        net = policy.init(key_init, outer_infos)
        descr = self.description_fn(net, key_metrics)
        fit = self.fitness_fn(net, key_fit)
        return fit, descr, None