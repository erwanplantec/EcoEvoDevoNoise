from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree

type Genotype = PyTree


class CrossoverFunction(eqx.Module, ABC):
    @abstractmethod
    def __call__(self, genotype_a: Genotype, genotype_b: Genotype, key: jax.Array) -> Genotype:
        raise NotImplementedError()


class UniformCrossover(CrossoverFunction):
    """Each gene position independently drawn from parent A or B with probability p."""
    p: float = 0.5  # probability of taking gene from parent A

    def __call__(self, genotype_a: Genotype, genotype_b: Genotype, key: jax.Array) -> Genotype:
        flat_a, shaper = ravel_pytree(genotype_a)
        flat_b, _ = ravel_pytree(genotype_b)
        mask = jr.bernoulli(key, self.p, flat_a.shape)
        child = jnp.where(mask, flat_a, flat_b)
        return shaper(child)


class ArithmeticCrossover(CrossoverFunction):
    """Blend child = α·a + (1-α)·b, with α sampled from Uniform(alpha_low, alpha_hi)."""
    alpha_low: float = 0.5
    alpha_hi: float = 0.5

    def __call__(self, genotype_a: Genotype, genotype_b: Genotype, key: jax.Array) -> Genotype:
        flat_a, shaper = ravel_pytree(genotype_a)
        flat_b, _ = ravel_pytree(genotype_b)
        alpha = jr.uniform(key, minval=self.alpha_low, maxval=self.alpha_hi)
        child = alpha * flat_a + (1.0 - alpha) * flat_b
        return shaper(child)


class SinglePointCrossover(CrossoverFunction):
    """Genes before a random cut-point come from A, genes after come from B."""

    def __call__(self, genotype_a: Genotype, genotype_b: Genotype, key: jax.Array) -> Genotype:
        flat_a, shaper = ravel_pytree(genotype_a)
        flat_b, _ = ravel_pytree(genotype_b)
        n = flat_a.shape[0]
        cut = jr.randint(key, (), minval=1, maxval=n)
        child = jnp.where(jnp.arange(n) < cut, flat_a, flat_b)
        return shaper(child)


class IsolineVariation(CrossoverFunction):
    """
    Iso+Line-DD variation operator (Vassiliades & Mouret, 2018).

    child = (a + iso_noise) + line_noise * (b - a)

    iso_sigma  : isotropic Gaussian noise spread around parent a
    line_sigma : scalar noise controlling how far along the a→b line to step
    """
    iso_sigma: float = 0.005
    line_sigma: float = 0.05

    def __call__(self, genotype_a: Genotype, genotype_b: Genotype, key: jax.Array) -> Genotype:
        flat_a, shaper = ravel_pytree(genotype_a)
        flat_b, _      = ravel_pytree(genotype_b)
        k_iso, k_line  = jr.split(key)
        iso_noise  = jr.normal(k_iso,  flat_a.shape) * self.iso_sigma
        line_noise = jr.normal(k_line, ())            * self.line_sigma
        child = (flat_a + iso_noise) + line_noise * (flat_b - flat_a)
        return shaper(child)
