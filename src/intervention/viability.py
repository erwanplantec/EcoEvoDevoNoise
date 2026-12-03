from .core import Intervention, TrainState
from .utils import empty_cells

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float

class WarmupViabilityIntervention(Intervention):
    """Restrict niches to a circular zone for `warmup` steps, then lift all constraints. An individual is
    removed if its niche (with `ga`: the niche of its descriptor) is outside the zone."""
    # ------------------------------------------------------------------
    center: jax.Array
    width: float
    warmup: int
    # ------------------------------------------------------------------
    def __init__(self, warmup: int, width: float = 0.1, center: tuple[float, float] = (0.15, 0.15)):
        self.center = jnp.asarray(center)
        self.width = width
        self.warmup = warmup
    # ------------------------------------------------------------------
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire

        def _intervene(repertoire):
            dists = jnp.linalg.norm(repertoire.centroids - self.center[None], axis=-1)
            viability_msk = dists < self.width
            return empty_cells(repertoire, ~viability_msk[repertoire.cell_ids()])

        repertoire = jax.lax.cond(
            state.steps < self.warmup,
            _intervene,
            lambda r: r,
            repertoire,
        )
        return state.replace(repertoire=repertoire)
    # ------------------------------------------------------------------
    def sample_state(self, key: jax.Array, shape=()):
        return None
    # ------------------------------------------------------------------
    def init(self, key: jax.Array):
        return None


class FixedViabilityZone(Intervention):
    # ------------------------------------------------------------------
    width: float
    a: Float
    c: jax.Array
    t_start: int|Float
    t_stop: int|Float|None
    # ------------------------------------------------------------------
    def __init__(self, t_start: int=0, t_stop: int|None=None, width: float=0.1, angle: float=0.0, origin: tuple[float,float]=(0.15,0.15)):
        x, y = origin
        self.width = width
        self.a = jnp.tan(angle)
        self.c = y - self.a*x
        self.t_start = t_start
        self.t_stop = t_stop if t_stop is not None is not None else jnp.inf
    # ------------------------------------------------------------------
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire

        def _intervene(repertoire):
            centroids = repertoire.centroids
            xs, ys = centroids.T
            dists_to_line = jnp.abs(self.a*xs-ys+self.c) / jnp.sqrt(self.a**2 + 1)
            viability_msk = dists_to_line < self.width
            repertoire = empty_cells(repertoire, ~viability_msk)
            return repertoire

        repertoire = jax.lax.cond((state.steps > self.t_start) & (state.steps < self.t_stop),
                                  _intervene,
                                  lambda r: r,
                                  repertoire)

        return state.replace(repertoire=repertoire)
    # ------------------------------------------------------------------
    def sample_state(self, key: jax.Array, shape=...):
        return None
    # ------------------------------------------------------------------
    def init(self, key: jax.Array):
        return None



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
        elif self.state_mode=="full" or self.state_mode=="random":
            e = x * 2.0 + 1.0
            if e.ndim==0:
                e = e[None]
            return e
        else:
            raise ValueError("state mode")
    # ---
    def sample_state(self, key: jax.Array, shape=()):
        return jr.choice(key, self.centers, shape=shape)


class ContinuousViabilityInterventionParams(PyTreeNode):
    env_state: jax.Array

class ContinuousViabilityIntervention(Intervention):
    # ---
    def __init__(self, sigma: float=0.05, move_distribution="normal", viability_zone_width: float=0.1,  base_zone_width: float=0.1,
                 move_probability: float=1.0, state_mode: str="env"):
        self.sigma = sigma
        self.move_distribution = move_distribution
        self.base_zone_width = base_zone_width
        self.viability_zone_width = viability_zone_width
        self.move_probability = move_probability
        self.base_zone_center = jnp.asarray([0.15, 0.15])
        self.state_mode = state_mode
    # ---
    def init(self, key):
        env_state = self.sample_state(key)
        return ContinuousViabilityInterventionParams(env_state=env_state)
    # ---
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire
        prms = state.intervention_prms
        is_viable = (
            (jnp.linalg.norm(repertoire.centroids - prms.env_state[None], axis=-1) < self.viability_zone_width)
            | (jnp.linalg.norm(repertoire.centroids - self.base_zone_center[None], axis=-1) < self.base_zone_width)
        )
        repertoire = empty_cells(repertoire, ~is_viable)
        prms = self._update_prms(prms, key)
        return state.replace(repertoire=repertoire, intervention_prms=prms)
    # ---
    def _update_prms(self, prms: ContinuousViabilityInterventionParams, key: jax.Array):
        key_move, key_delta = jr.split(key)
        is_moving = jr.bernoulli(key_move, p=self.move_probability)
        if self.move_distribution=="normal":
            delta = jr.normal(key_delta, (2,)) * self.sigma
        elif self.move_distribution=="lognormal":
            delta = jr.lognormal(key_delta, self.sigma, (2,))
        else:
            raise ValueError
        new_state = jnp.clip(prms.env_state+delta,
                             self.viability_zone_width,
                             1.0 - self.viability_zone_width)
        new_state = jax.lax.select(is_moving, new_state, prms.env_state)
        new_prms = ContinuousViabilityInterventionParams(env_state=new_state)
        return new_prms
    # ---
    def sample_state(self, key: jax.Array, shape=()):
        return jr.uniform(key, (*shape, 2), minval=self.viability_zone_width, maxval=1.0-self.viability_zone_width)


if __name__ == '__main__':

    import matplotlib.pyplot as plt
    
    angle = jnp.pi/3
    width = .01
    x, y = origin = (0.15, 0.15)
    width = width
    a = jnp.tan(angle)
    c = y - a*x

    xs, ys = centroids = jnp.mgrid[:20, :20].reshape(2, -1) / 19

    dists_to_line = jnp.abs(a*xs-ys+c) / jnp.sqrt(a**2 + 1)
    viability_msk = dists_to_line < width

    print(viability_msk.mean())
    plt.imshow(viability_msk.reshape(20,20).T, origin="lower")
    plt.show()









