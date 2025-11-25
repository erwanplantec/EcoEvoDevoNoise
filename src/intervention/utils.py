import jax
import jax.numpy as jnp

from ..qd.mapelites import MapElitesRepertoire
from ..qd.spe_mapelites import SpecialisationRepertoire

def empty_cells(repertoire: MapElitesRepertoire, deletion_mask: jax.Array):
    repertoire = repertoire.replace(fitnesses=jnp.where(deletion_mask, -jnp.inf, repertoire.fitnesses))
    if isinstance(repertoire, SpecialisationRepertoire):
        repertoire = repertoire.replace(spe_scores=jnp.where(deletion_mask, -jnp.inf, repertoire.spe_scores))
    return repertoire