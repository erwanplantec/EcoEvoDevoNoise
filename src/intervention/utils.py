import jax
import jax.numpy as jnp

from ..qd.mapelites import MapElitesRepertoire

def empty_cells(repertoire: MapElitesRepertoire, deletion_mask: jax.Array):
    repertoire = repertoire.replace(fitnesses=jnp.where(deletion_mask, -jnp.inf, repertoire.fitnesses))
    return repertoire