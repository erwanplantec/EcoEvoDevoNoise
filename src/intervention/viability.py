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
    def __init__(self, nb_zones: int=16, zone_width: float=0.1, move_frequency: int=100, state_mode: str="full", switch_mode: str="sequential") -> None:
        self.centers = jnp.linspace(zone_width/2, 1.0-(zone_width/2), nb_zones)
        self.half_zone_width = zone_width/2
        self.move_frequency = move_frequency
        self.state_mode = state_mode
        self.switch_mode = switch_mode
    # ---
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire
        prms = state.intervention_prms; assert isinstance(prms, ViabilityInterventionPrms)
        viability_mask = jax.vmap(self._descriptor_is_viable, in_axes=(0, None))(repertoire.centroids, prms)
        repertoire = empty_cells(repertoire, ~viability_mask)
        prms = self._update_prms(prms, key)
        return state.replace(repertoire=repertoire, intervention_prms=prms)
    # ---
    def _descriptor_is_viable(self, descriptor: jax.Array, prms: ViabilityInterventionPrms):
        return jnp.abs(descriptor[1] - self.centers[prms.zone_id]) < self.half_zone_width
    # ---
    def init(self, key: jax.Array):
        x = self.centers[0]
        e = self._get_state(x, key)
        return ViabilityInterventionPrms(zone_id=jnp.zeros((), dtype=jnp.uint16), 
                                         time_since_move=jnp.zeros((), dtype=jnp.uint16),
                                         env_state=e)
    # ---
    def _update_prms(self, prms: ViabilityInterventionPrms, key: jax.Array):
        k1, k2 = jr.split(key)
        time_elapsed = prms.time_since_move
        if self.switch_mode=="random":
            new_zone_id = jr.choice(k1, len(self.centers))
        elif self.switch_mode=="sequential":
            new_zone_id = (prms.zone_id+1)%len(self.centers)
        else: 
            raise ValueError(f"non valid switch_mode: {self.switch_mode}")
        new_prms = jax.lax.cond(time_elapsed>self.move_frequency,
                                lambda prms: prms.replace(zone_id=new_zone_id, 
                                                          time_since_move=jnp.zeros((), dtype=jnp.uint16)),
                                lambda prms: prms.replace(time_since_move=prms.time_since_move+1),
                                prms)
        new_prms = new_prms.replace(env_state=self._get_state(self.centers[new_prms.zone_id], k2))
        return new_prms
    # ---
    def _get_state(self, x: jax.Array, key: jax.Array):
        if self.state_mode=="zero":
            return jnp.zeros((1,))
        elif self.state_mode=="random":
            return jr.normal(key, (1,))
        elif self.state_mode=="full":
            e = x * 2.0 + 1.0
            if e.ndim==0:
                e = e[None]
            return e
        else:
            raise ValueError("state mode")
    # ---
    def sample_state(self, key: jax.Array, shape=()):
        return jr.choice(key, self.centers, shape=shape)


