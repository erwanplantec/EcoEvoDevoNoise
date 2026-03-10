from pandas._libs.lib import u8max
from .core import Intervention, TrainState
from .utils import empty_cells

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float

class IslandTopology(Intervention):
    # ------------------------------------------------------------------
    centers: jax.Array
    islands_width: float
    # ------------------------------------------------------------------
    def __init__(self, resolution: int, islands_width: float):
        xs =  jnp.linspace(0.15, 0.85, resolution)
        ys =  jnp.linspace(0.15, 0.85, resolution)
        centers = [[x,y] for x in xs for y in ys]
        self.centers = jnp.asarray(centers)
        self.islands_width = islands_width
    # ------------------------------------------------------------------
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire
        centroids = repertoire.centroids
        dists = jnp.linalg.norm(centroids[:,None]-self.centers[None], axis=-1)
        valid_centroids = dists.min(-1) < self.islands_width

        repertoire = empty_cells(repertoire, ~valid_centroids)

        return state.replace(repertoire=repertoire)
    # ------------------------------------------------------------------
    def sample_state(self, key: jax.Array, shape=...):
        return None
    # ------------------------------------------------------------------
    def init(self, key: jax.Array):
        return None
