from .core import Intervention, TrainState
from .utils import empty_cells

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr

class ViabilityInterventionPrms(PyTreeNode):
    zone_id: jax.Array
    time_since_move: jax.Array
    env_state: jax.Array

class ViabilityIntervention(Intervention):
    # ---
    def __init__(self, nb_zones: int=16, zone_width: float=0.1, move_frequency: int=100, zero_state: bool=False) -> None:
        self.centers = jnp.linspace(zone_width/2, 1.0-(zone_width/2), nb_zones)
        self.half_zone_width = zone_width/2
        self.move_frequency = move_frequency
        self.zero_state = zero_state
    # ---
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire
        prms = state.intervention_prms; assert isinstance(prms, ViabilityInterventionPrms)
        viability_mask = jnp.abs(repertoire.centroids[:,1] - self.centers[prms.zone_id]) < self.half_zone_width
        repertoire = empty_cells(repertoire, ~viability_mask)
        prms = self._update_prms(prms)
        return state.replace(repertoire=repertoire, intervention_prms=prms)
    # ---
    def init(self, key: jax.Array):
        return ViabilityInterventionPrms(zone_id=jnp.zeros((), dtype=jnp.uint16), 
                                         time_since_move=jnp.zeros((), dtype=jnp.uint16),
                                         env_state=self._get_state(self.centers[0]))
    # ---
    def _update_prms(self, prms: ViabilityInterventionPrms):
        time_elapsed = prms.time_since_move
        new_prms = jax.lax.cond(time_elapsed>self.move_frequency,
                                lambda prms: prms.replace(zone_id=(prms.zone_id+1)%len(self.centers), 
                                                          time_since_move=jnp.zeros((), dtype=jnp.uint16)),
                                lambda prms: prms.replace(time_since_move=prms.time_since_move+1),
                                prms)
        new_prms = new_prms.replace(env_state=self._get_state(self.centers[new_prms.zone_id]))
        return new_prms
    # ---
    def _get_state(self, x):
        if self.zero_state:
            return jnp.zeros((1,))
        else:
            e = x * 2.0 + 1.0
            if e.ndim==0:
                e = e[None]
            return e


