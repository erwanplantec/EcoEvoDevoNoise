from abc import ABC, abstractmethod
import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import PyTree

type Genotype = PyTree


class MutationFunction(eqx.Module, ABC):
	@abstractmethod
	def __call__(self, genotype: Genotype, key: jax.Array)->Genotype:
		raise NotImplementedError()

class ContinuousMutation(MutationFunction):
	# ---
	sigma_mut: float
	mut_rate: float
	# ---
	def __call__(self, genotype: Genotype, key: jax.Array) -> Genotype:
		k1, k2 = jr.split(key)
		flat_genotype, shaper = ravel_pytree(genotype)
		mutation = jr.normal(k1, flat_genotype.shape)*self.sigma_mut
		mutation = mutation * jr.bernoulli(k2, p=self.mut_rate)
		new_genotype = flat_genotype + mutation
		return shaper(new_genotype)

class EvolvableMutation(MutationFunction):
	# ------------------------------------------------------------------
	mut_rate: float
	sigma_mut: float
	# ------------------------------------------------------------------
	def __call__(self, genotype: Genotype, key: jax.Array) -> Genotype:
		# ---
		assert hasattr(genotype, "sigma_mut")
		# ---
		k1, k2 = jr.split(key)
		flat_genotype, shaper = ravel_pytree(genotype)
		mutation = jr.normal(k1, flat_genotype.shape)*jnp.clip(genotype.sigma_mut, 1e-6)
		mutation = mutation * jr.bernoulli(k2, p=self.mut_rate)
		new_genotype = flat_genotype + mutation
		return shaper(new_genotype)

