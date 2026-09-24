from abc import ABC, abstractmethod
import jax
import jax.nn as jnn
import jax.numpy as jnp
import equinox as eqx
from typing import Callable
from flax.struct import PyTreeNode
from jaxtyping import PyTree, Float

class NN(PyTreeNode):
	v: jax.Array
	W: jax.Array
	b: jax.Array
	# ---
	mask: jax.Array

class SENN(NN):
	x: jax.Array

type PolicyState=PyTree

class Policy(eqx.Module,ABC):
    #-------------------------------------------------------------------
    """Abstract class for Policy definition
    """
	#-------------------------------------------------------------------
    @abstractmethod
    def __call__(self, obs: PyTree, state: PolicyState, key: jax.Array)->PolicyState:
        """make a forward pass of the network and returns updated state"""
        raise NotImplementedError()
	#-------------------------------------------------------------------
    @abstractmethod
    def init(self, key: jax.Array, outer_infos: PyTree)->PolicyState:
        raise NotImplementedError()
	#-------------------------------------------------------------------

class CTRNN(NN):
    tau: jax.Array
    gain: jax.Array

class SECTRNN(SENN):
    tau: jax.Array
    gain: jax.Array

@eqx.filter_jit
def forward_ctrnn(ctrnn: CTRNN|SECTRNN, I: jax.Array, dt: float=0.1, f: Callable=jnn.tanh):
    y  = f(ctrnn.gain*(ctrnn.v+ctrnn.b)) * ctrnn.mask
    dv = - (ctrnn.v) + jnp.matmul(ctrnn.W, y) + I
    v  = ctrnn.v + dt * (1/ctrnn.tau)  * dv
    v = jnp.clip(v, -5.0, 5.0)
    return v * ctrnn.mask

class RNNPolicy(Policy):
    activation_fn: Callable
    iters: int

    def __init__(self, T: int = 1, activation_fn=jnn.tanh):
        self.activation_fn = getattr(jnn, activation_fn) if isinstance(activation_fn, str) else activation_fn
        self.iters = T

    def __call__(self, obs: jax.Array, state: NN, key: jax.Array) -> NN:
        def _step(i, s):
            v = self.activation_fn(jnp.matmul(s.W, s.v) + obs + s.b) * s.mask
            return s.replace(v=v)
        return jax.lax.fori_loop(0, self.iters, _step, state)


class CTRNNPolicy(Policy):
    # --- CTRNN params ---
    activation_fn: Callable
    dt: float
    iters: int
    # ---
    def __init__(self, 
                 dt=0.1, 
                 T=1.0, 
                 activation_fn=jnn.tanh):
        self.activation_fn = getattr(jnn, activation_fn) if isinstance(activation_fn, str) else activation_fn 
        self.dt = dt
        self.iters = int(T//dt)
    # ---
    def __call__(self, obs: jax.Array, state: CTRNN|SECTRNN, key: jax.Array):
        # forward network
        forward_fn = lambda i, state: state.replace(
            v=forward_ctrnn(state, obs, dt=self.dt, f=self.activation_fn))
        state = jax.lax.fori_loop(0, self.iters, forward_fn, state)
        return state
    # ---

