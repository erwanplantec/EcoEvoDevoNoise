from numpy import asarray
from .policy import Policy, PolicyState

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree

class GRN(Policy):
    # ------------------------------------------------------------------
    M: int
    J: jax.Array
    alpha: jax.Array
    s0: jax.Array
    sigma: float
    bias: jax.Array
    # ---
    dt: float
    T: float
    low_bound: float
    high_bound: float
    # ------------------------------------------------------------------
    def __init__(self, nb_genes: int, sigma: float, dt: float=0.03, T: float=10.0, pzero: float=0.75, low_bound: float=0.0, high_bound: float=1.0, *, key: jax.Array):
        self.M = nb_genes
        
        kJ, ka = jr.split(key)
        pnotzero = (1-pzero)/2
        self.J = jr.choice(kJ, jnp.asarray([0., 1., -1.]), (nb_genes,)*2, p=jnp.asarray([pzero, pnotzero, pnotzero]))
        self.alpha = jnp.ones(nb_genes)
        self.s0 = jnp.zeros(nb_genes)
        self.bias = jnp.zeros(nb_genes)
        self.T = T
        self.dt = dt
        self.sigma = sigma
        self.low_bound = low_bound
        self.high_bound = high_bound
    # ------------------------------------------------------------------
    def __call__(self, obs: PyTree, state: PolicyState, key: jax.Array) -> PolicyState:
        pass
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> jax.Array:
        """"""
        def _step(s, k):
            s = self.step(s, k)
            return s, None
        s, _ = jax.lax.scan(_step, self.s0, jr.split(key, int(self.T//self.dt)))
        return s
    # ------------------------------------------------------------------
    def step(self, s: jax.Array, key: jax.Array)->jax.Array:
        ds = -self.alpha*s + jnn.tanh(jnp.dot(self.J, s)) + self.bias + self.sigma*jr.normal(key, (self.M,))
        return jnp.clip(s + self.dt * ds, self.low_bound, self.high_bound)
        
