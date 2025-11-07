from .core import Task
from .kpx import KheperaxInterfaceSE

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.nn as jnn
from flax.struct import PyTreeNode
from jaxtyping import PyTree
        

class State(PyTreeNode):
    pos: jax.Array
    heading: jax.Array


DESCRIPTORS = {
    "xy": lambda *args: args[0].pos
}

class SimpleTask(Task):

    # ---

    def __init__(self, prms_to_policy, interface="se", descriptor="xy", radius=0.01, interface_kws={}, max_steps=500, dt=1.0):

        super().__init__(prms_to_policy)

        if interface=="se":
            self.interface=KheperaxInterfaceSE(**interface_kws)
        else:
            raise ValueError

        self.description_fn = DESCRIPTORS[descriptor]
        self.max_steps = max_steps
        self.dt = dt

    # ---

    def eval(self, policy_prms: PyTree, key: jax.Array) -> tuple[jax.Array, jax.Array, PyTree | None]:

        policy = self.prms_to_policy(policy_prms)
        (env_state, policy_state, infos), _ = self.rollout(policy, key, steps=self.max_steps, with_trace=False)
        fitness = infos["cum_rewards"]
        descriptor = self.description_fn(env_state)
        return fitness, descriptor, None

    # ---

    def rollout(self, policy, key, steps=500, with_trace=False):
        
        key_rollout, key_init_policy, key_init_env, key_init_interface = jr.split(key, 4)
        policy_state = policy.init(key_init_policy)
        env_state = self.reset()
        interface_state = self.interface.init(policy_state, key_init_interface)
        
        def _step(carry, key):
            env_state, policy_state, info = carry

            key_encode, key_decode, key_policy, key_env = jr.split(key, 4)
            x = jnp.zeros_like(policy_state.v)  
            policy_state = policy(x, policy_state, key_policy)
            action = self.interface.decode(policy_state, interface_state, key_decode) #type:ignore

            env_state, reward = self.step(action, env_state)

            info["cum_rewards"] = info["cum_rewards"] + reward
            info["steps"] = info["steps"] + 1

            trace = env_state if with_trace else None

            return (env_state, policy_state, info), trace

        infos = {"cum_rewards": 0.0, "steps": 0}
        final_state, trace = jax.lax.scan(
            _step, (env_state, policy_state, infos),
            jr.split(key_rollout, self.max_steps)
        )

        return final_state, trace

    # ---
    def reset(self, key=None):
        return State(pos=jnp.full(2, 0.5), heading=jnp.pi/2)
    # ---

    def step(self, action, state):

        radius = 1.0
        action = jnp.clip(action, -1.0, 1.0) * 0.025
        def _if_not_equal(pos, heading, vr, vl):
            l = radius*2
            r = radius * (vl+vr) / (vr-vl)
            icc = pos + jnp.array([-r*jnp.sin(heading),r*jnp.cos(heading)], dtype=pos.dtype)
            omega = (vr-vl)/l
            omega = omega * self.dt
            rotation_matrix = jnp.array([[jnp.cos(omega), -jnp.sin(omega)],
                                         [jnp.sin(omega),  jnp.cos(omega)]], dtype=pos.dtype)
            pos = rotation_matrix @ (pos-icc) + icc
            heading = jnp.mod(heading + omega, 2*jnp.pi)
            return pos, heading

        def _if_equal(pos, heading, vr, vl):
            pos = pos + vr*jnp.array([jnp.cos(heading), jnp.sin(heading)], dtype=pos.dtype) * self.dt
            return pos, heading

        vl, vr = action
        reward = - jnp.linalg.norm(action)
        is_equal = jnp.abs(vr-vl)<1e-5
        new_pos, new_heading = jax.lax.cond(is_equal, _if_equal, _if_not_equal, state.pos, state.heading, vr, vl)
        out_of_bounds = jnp.any(new_pos<0.0) | jnp.any(new_pos>1.0)
        new_state = State(new_pos, new_heading)
        state = jax.lax.cond(
            out_of_bounds, 
            lambda : state, 
            lambda : new_state
        )
        return state, reward


if __name__ == "__main__":
    env = SimpleTask(None)
    st = env.reset(); print(st)
    a = jnp.ones(2)
    for _ in range(10):
        st = env.step(a, st)


