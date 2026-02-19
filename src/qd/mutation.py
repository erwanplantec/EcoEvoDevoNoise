from abc import ABC, abstractmethod
import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import PyTree
import numpy as np

type Genotype = PyTree


class MutationFunction(eqx.Module, ABC):
	@abstractmethod
	def __call__(self, genotype: Genotype, key: jax.Array, genotype_infos: PyTree)->Genotype:
		raise NotImplementedError()

class ContinuousMutation(MutationFunction):
	# ---
	sigma_mut: float
	mut_rate: float
	# ---
	def __call__(self, genotype: Genotype, key: jax.Array, genotype_infos: PyTree=None) -> Genotype:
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
	def __call__(self, genotype: Genotype, key: jax.Array, genotype_infos: PyTree=None) -> Genotype:
		# ---
		assert hasattr(genotype, "sigma_mut")
		# ---
		k1, k2 = jr.split(key)
		flat_genotype, shaper = ravel_pytree(genotype)
		mutation = jr.normal(k1, flat_genotype.shape)*jnp.clip(genotype.sigma_mut, 1e-6)
		mutation = mutation * jr.bernoulli(k2, p=self.mut_rate)
		new_genotype = flat_genotype + mutation
		return shaper(new_genotype)

class AnnealedMutation(MutationFunction):
	# ------------------------------------------------------------------
	mut_rate: float
	sigma_zero: float
	decay: float
	sigma_min: float
	warmup: float|int=0
	decay_mode: str="linear"
	# ------------------------------------------------------------------
	def __call__(self, genotype: Genotype, key: jax.Array, genotype_infos: PyTree) -> Genotype:
		k1, k2 = jr.split(key)
		flat_genotype, shaper = ravel_pytree(genotype)
		gen = jnp.clip(genotype_infos.generation.astype(jnp.float32)-self.warmup, 0.0) #start counting after warmu
		if self.decay_mode == "linear":
			sigma = jnp.clip(self.sigma_zero - self.decay*gen, self.sigma_min, self.sigma_zero)
		elif self.decay_mode == "exp":
			sigma = self.sigma_zero * jnp.exp(-gen*self.decay)
		else:
			raise ValueError(f"no decay mode: {self.decay_mode}")
		mutation = jr.normal(k1, flat_genotype.shape)*sigma
		mutation = mutation * jr.bernoulli(k2, p=self.mut_rate)
		new_genotype = flat_genotype + mutation
		return shaper(new_genotype)
	# ------------------------------------------------------------------
