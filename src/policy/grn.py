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
    # ------------------------------------------------------------------
    def __init__(self, nb_genes: int, sigma: float, key: jax.Array):
        self.M = nb_genes
        kJ, ka = jr.split(key)
        self.J = jr.normal(kJ, (self.M, self.M))
        self.alpha = jnp.ones(nb_genes)
        self.s0 = jnp.zeros(nb_genes)
        self.bias = jnp.zeros(nb_genes)
        self.sigma = sigma
    # ------------------------------------------------------------------
    def __call__(self, obs: PyTree, state: jax.Array, key: jax.Array) -> jax.Array:
        """One GRN step. Returns ds — the full derivative vector (shape M,)."""
        return -self.alpha * state + jnn.tanh(jnp.dot(self.J, state)) + self.bias + self.sigma * jr.normal(key, (self.M,))
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> jax.Array:
        """Return zero initial gene expression state."""
        return jnp.zeros(self.M)
        
