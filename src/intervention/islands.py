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
    warmup: int
    warmup_center: jax.Array
    warmup_width: float
    # ------------------------------------------------------------------
    def __init__(self, resolution: int, islands_width: float,
                 warmup: int = 0, warmup_width: float = 0.1,
                 warmup_center: tuple[float, float] = (0.15, 0.15)):
        xs = jnp.linspace(0.15, 0.85, resolution)
        ys = jnp.linspace(0.15, 0.85, resolution)
        centers = [[x, y] for x in xs for y in ys]
        self.centers = jnp.asarray(centers)
        self.islands_width = islands_width
        self.warmup = warmup
        self.warmup_center = jnp.asarray(warmup_center)
        self.warmup_width = warmup_width
    # ------------------------------------------------------------------
    def __call__(self, state: TrainState, key: jax.Array) -> TrainState:
        repertoire = state.repertoire
        centroids = repertoire.centroids

        def _islands(repertoire):
            dists = jnp.linalg.norm(centroids[:, None] - self.centers[None], axis=-1)
            valid = dists.min(-1) < self.islands_width
            return empty_cells(repertoire, ~valid)

        def _warmup(repertoire):
            dists = jnp.linalg.norm(centroids - self.warmup_center[None], axis=-1)
            valid = dists < self.warmup_width
            return empty_cells(repertoire, ~valid)

        repertoire = jax.lax.cond(
            state.steps < self.warmup,
            _warmup,
            _islands,
            repertoire,
        )
        return state.replace(repertoire=repertoire)
    # ------------------------------------------------------------------
    def sample_state(self, key: jax.Array, shape=...):
        return None
    # ------------------------------------------------------------------
    def init(self, key: jax.Array):
        return None
