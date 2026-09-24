from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree

from .mapelites import MapElitesRepertoire


class PairingStrategy(eqx.Module, ABC):
    """
    Selects a second parent genotype for each individual in pool_a.

    __call__(repertoire, pool_a, key) -> genotypes  shape (N, ...)
    """
    @abstractmethod
    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        raise NotImplementedError()


class RandomPairing(PairingStrategy):
    """Uniform random second parent — independent of pool_a."""

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        N = jax.tree.leaves(pool_a.genotypes)[0].shape[0]
        pool_b = repertoire.select(key, N)
        return pool_b.genotypes


class LocalPairing(PairingStrategy):
    """
    Softmax-weighted sampling in centroid space.

    For each parent_a at centroid c_i, occupied cell j gets weight:
        w_ij = exp(-||c_i - centroid_j||² / temperature)

    Smaller temperature = more local (partners closer in descriptor space).
    exclude_self: mask out the parent's own cell so it cannot pair with itself.
    """
    temperature: float
    exclude_self: bool = True

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        # pool_a.centroids: (N, B) — centroid of each parent's MAP cell
        # repertoire.centroids: (C, B)
        dists_sq = jnp.sum(
            (pool_a.centroids[:, None, :] - repertoire.centroids[None, :, :]) ** 2,
            axis=-1,
        )  # (N, C)

        occupied = repertoire.is_occupied()  # (C,)
        log_weights = -dists_sq / self.temperature  # (N, C)
        log_weights = jnp.where(occupied[None, :], log_weights, -jnp.inf)

        if self.exclude_self:
            C = repertoire.num_centroids
            self_mask = pool_a.niche_ids[:, None] == jnp.arange(C, dtype=pool_a.niche_ids.dtype)[None, :]
            log_weights = jnp.where(self_mask, -jnp.inf, log_weights)

        N = log_weights.shape[0]
        keys = jr.split(key, N)
        # jr.categorical applies Gumbel-max trick — equivalent to sampling from softmax
        indices = jax.vmap(jr.categorical)(keys, log_weights)  # (N,)

        return jax.tree.map(lambda g: g[indices], repertoire.genotypes)


class RadiusPairing(PairingStrategy):
    """
    Samples a second parent uniformly at random from occupied cells
    within a fixed radius in centroid space.
    If no occupied cell falls within the radius, falls back to the nearest occupied cell.
    exclude_self: mask out the parent's own cell.
    """
    radius: float
    exclude_self: bool = True

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        dists = jnp.sqrt(jnp.sum(
            (pool_a.centroids[:, None, :] - repertoire.centroids[None, :, :]) ** 2,
            axis=-1,
        ))  # (N, C)

        occupied = repertoire.is_occupied()  # (C,)
        in_radius = (dists < self.radius) & occupied[None, :]  # (N, C)

        if self.exclude_self:
            C = repertoire.num_centroids
            self_mask = pool_a.niche_ids[:, None] == jnp.arange(C, dtype=pool_a.niche_ids.dtype)[None, :]
            in_radius = in_radius & ~self_mask

        # uniform weights inside radius; fall back to nearest if radius is empty
        has_neighbor = in_radius.any(axis=-1, keepdims=True)  # (N, 1)
        fallback = jnp.where(occupied[None, :], -dists, jnp.inf)  # nearest occupied
        log_weights = jnp.where(in_radius, 0.0, -jnp.inf)         # uniform in radius
        log_weights = jnp.where(has_neighbor, log_weights, fallback)

        N = log_weights.shape[0]
        indices = jax.vmap(jr.categorical)(jr.split(key, N), log_weights)  # (N,)
        return jax.tree.map(lambda g: g[indices], repertoire.genotypes)


class GeneticDistancePairing(PairingStrategy):
    """
    Samples a second parent uniformly from occupied cells whose flattened
    genotype is within Euclidean distance max_dist of the first parent's genotype.
    Falls back to the nearest genotype if no cell falls within max_dist.
    """
    max_dist: float
    exclude_self: bool = True

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        # flatten all genotypes to (C, G) and (N, G)
        flat_repertoire = jax.vmap(lambda g: ravel_pytree(g)[0])(repertoire.genotypes)   # (C, G)
        flat_pool_a     = jax.vmap(lambda g: ravel_pytree(g)[0])(pool_a.genotypes)       # (N, G)

        # pairwise euclidean distances (N, C)
        dists = jnp.sqrt(jnp.sum(
            (flat_pool_a[:, None, :] - flat_repertoire[None, :, :]) ** 2,
            axis=-1,
        ))

        occupied = repertoire.is_occupied()  # (C,)
        in_range = (dists < self.max_dist) & occupied[None, :]  # (N, C)

        if self.exclude_self:
            C = repertoire.num_centroids
            self_mask = pool_a.niche_ids[:, None] == jnp.arange(C, dtype=pool_a.niche_ids.dtype)[None, :]
            in_range = in_range & ~self_mask

        # uniform within range; fall back to nearest if range is empty
        has_neighbor = in_range.any(axis=-1, keepdims=True)  # (N, 1)
        log_weights = jnp.where(in_range, 0.0, -jnp.inf)
        fallback_weights = jnp.where(occupied[None, :], -dists, jnp.inf)
        log_weights = jnp.where(has_neighbor, log_weights, fallback_weights)

        N = log_weights.shape[0]
        indices = jax.vmap(jr.categorical)(jr.split(key, N), log_weights)  # (N,)
        return jax.tree.map(lambda g: g[indices], repertoire.genotypes)


class SoftGeneticPairing(PairingStrategy):
    """
    Softmax-weighted sampling in genotype space.

    For each parent_a with flattened genotype g_i, occupied cell j gets weight:
        w_ij = exp(-||g_i - g_j||² / temperature)

    No hard cutoff — probability decreases smoothly with genetic distance.
    Smaller temperature = stronger preference for genetically similar partners.
    """
    temperature: float
    exclude_self: bool = True

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,
    ) -> PyTree:
        flat_repertoire = jax.vmap(lambda g: ravel_pytree(g)[0])(repertoire.genotypes)  # (C, G)
        flat_pool_a     = jax.vmap(lambda g: ravel_pytree(g)[0])(pool_a.genotypes)      # (N, G)

        dists_sq = jnp.sum(
            (flat_pool_a[:, None, :] - flat_repertoire[None, :, :]) ** 2,
            axis=-1,
        )  # (N, C)

        occupied = repertoire.is_occupied()  # (C,)
        log_weights = -dists_sq / self.temperature
        log_weights = jnp.where(occupied[None, :], log_weights, -jnp.inf)

        if self.exclude_self:
            C = repertoire.num_centroids
            self_mask = pool_a.niche_ids[:, None] == jnp.arange(C, dtype=pool_a.niche_ids.dtype)[None, :]
            log_weights = jnp.where(self_mask, -jnp.inf, log_weights)

        N = log_weights.shape[0]
        indices = jax.vmap(jr.categorical)(jr.split(key, N), log_weights)  # (N,)
        return jax.tree.map(lambda g: g[indices], repertoire.genotypes)


class NearestNeighborPairing(PairingStrategy):
    """
    Deterministically selects the closest occupied cell in centroid space.
    exclude_self: skip the parent's own cell (default True, otherwise distance is 0).
    """
    exclude_self: bool = True

    def __call__(
        self,
        repertoire: MapElitesRepertoire,
        pool_a: MapElitesRepertoire,
        key: jax.Array,  # unused but kept for uniform interface
    ) -> PyTree:
        dists_sq = jnp.sum(
            (pool_a.centroids[:, None, :] - repertoire.centroids[None, :, :]) ** 2,
            axis=-1,
        )  # (N, C)

        occupied = repertoire.is_occupied()  # (C,)
        masked_dists = jnp.where(occupied[None, :], dists_sq, jnp.inf)

        if self.exclude_self:
            C = repertoire.num_centroids
            self_mask = pool_a.niche_ids[:, None] == jnp.arange(C, dtype=pool_a.niche_ids.dtype)[None, :]
            masked_dists = jnp.where(self_mask, jnp.inf, masked_dists)

        indices = jnp.argmin(masked_dists, axis=-1)  # (N,)
        return jax.tree.map(lambda g: g[indices], repertoire.genotypes)
