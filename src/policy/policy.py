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
    def init(self, key: jax.Array)->PolicyState:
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
        self.activation_fn = activation_fn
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

class DirectCTRNNPolicy(Policy):
    #-------------------------------------------------------------------
    W: jax.Array
    tau: jax.Array
    gain: jax.Array
    b: jax.Array
    #-------------------------------------------------------------------
    def __init__(self, nb_neurons):
        self.W = jnp.zeros((nb_neurons,nb_neurons))
        self.tau = jnp.zeros(nb_neurons)
        self.gain = jnp.zeros(nb_neurons)
        self.b = jnp.zeros(nb_neurons)
    #-------------------------------------------------------------------
    def init(self, key: jax.Array) -> PolicyState:
         return CTRNN(v=jnp.zeros_like(self.tau), W=self.W, tau=self.tau, 
                      b=self.b, gain=self.gain, mask=jnp.ones(self.b.shape, dtype=bool))