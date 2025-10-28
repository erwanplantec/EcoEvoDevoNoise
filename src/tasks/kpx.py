from os import sep

from ..policy import Policy
from .core import *

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from kheperax.tasks.main import KheperaxTask, KheperaxConfig
from flax.struct import PyTreeNode

class KheperaxDirectInterface(Interface):
    def init(self, network_state, key):
        return None
    def encode(self, obs, state, key):
        return obs
    def decode(self, network_state, state, key):
        return network_state.action

class KheperaxInterfaceState(PyTreeNode):
    #-------------------------------------------------------------------
    on_left_motor: jax.Array
    on_right_motor: jax.Array
    sensor_index: jax.Array
    #-------------------------------------------------------------------

class KheperaxInterfaceSE(Interface):
    #-------------------------------------------------------------------
    def __init__(self, nb_lasers: int=16, max_neuron_force: float=1.0, wheel_speed_gain: float=1.0, 
                 max_speed: float=10.0, max_distance_to_motor: float=0.5):
        self.nb_lasers = nb_lasers
        self.max_neuron_force = max_neuron_force
        self.wheel_speed_gain = wheel_speed_gain
        self.max_speed = max_speed 
        self.max_distance_to_motor = max_distance_to_motor
    #-------------------------------------------------------------------
    def init(self, network_state: NetworkState, key: jax.Array)->KheperaxInterfaceState:
        # sensor part
        is_sensor = network_state.s[:,0] > 0.5
        laser_angles = jnp.linspace(-jnp.pi, jnp.pi-(jnp.pi/self.nb_lasers), self.nb_lasers)
        neuron_pos = network_state.x
        # compute neuron angles based on their 2D position
        neuron_angles = jnp.arctan2(neuron_pos[:, 0], neuron_pos[:, 1])

        # find closest laser for each sensor neuron
        angle_diffs = jnp.abs(neuron_angles[:, None] - laser_angles[None, :])
        # handle wraparound at -pi/pi boundary
        angle_diffs = jnp.minimum(angle_diffs, 2*jnp.pi - angle_diffs)
        sensor_index = jnp.argmin(angle_diffs, axis=1)
        sensor_index = jnp.where(is_sensor, sensor_index, self.nb_lasers)

        # motor part
        xs = network_state.x
        left_motor_pos = jnp.array([-1.0, 0.0]) 
        right_motor_pos = jnp.array([1.0, 0.0])
        is_motor = (network_state.m > 0.5) & (network_state.mask)

        dist_to_left_motor = jnp.linalg.norm(xs-left_motor_pos[None], axis=-1)
        on_left_motor = (dist_to_left_motor < self.max_distance_to_motor) & is_motor

        dist_to_right_motor = jnp.linalg.norm(xs-right_motor_pos[None], axis=-1)
        on_right_motor = (dist_to_right_motor < self.max_distance_to_motor) & is_motor

        return KheperaxInterfaceState(on_left_motor=on_left_motor, on_right_motor=on_right_motor, sensor_index=sensor_index)
    #-------------------------------------------------------------------
    def encode(self, obs: Obs, state: KheperaxInterfaceState, key: jax.Array)->Input:
        laser_values = obs[:self.nb_lasers]
        inputs = laser_values[state.sensor_index]
        return inputs
    #-------------------------------------------------------------------
    def decode(self, network_state: NetworkState, state: KheperaxInterfaceState, key: jax.Array)->Action:
        left_motor_activations = jnp.where(state.on_left_motor, network_state.v*network_state.m, 0.0); assert isinstance(left_motor_activations, jax.Array)
        left_motor_activation = jnp.clip(left_motor_activations, -self.max_neuron_force, self.max_neuron_force).sum()
        right_motor_activations = jnp.where(state.on_right_motor, network_state.v*network_state.m, 0.0); assert isinstance(right_motor_activations, jax.Array)
        right_motor_activation = jnp.clip(right_motor_activations, -self.max_neuron_force, self.max_neuron_force).sum()
        left_wheel_speed = jnp.clip(left_motor_activation*self.wheel_speed_gain, -self.max_speed, self.max_speed)
        right_wheel_speed = jnp.clip(right_motor_activation*self.wheel_speed_gain, -self.max_speed, self.max_speed)
        action = jnp.array([left_wheel_speed, right_wheel_speed], dtype=jnp.float16)
        return action
    #-------------------------------------------------------------------


type Policy = PyTree


class KheperaxQDTask(Task):
    #-------------------------------------------------------------------
    def __init__(self, prms_to_policy: Callable, interface: str="se", 
                 map: str="standard", descriptor: str="xy", max_steps: int=500,
                 nb_lasers: int=16, max_neuron_force: float=1.0) -> None:

        assert descriptor in ["xy",]
        assert interface in ["se", "direct"]

        super().__init__(prms_to_policy)
        self.descriptor = descriptor
        self.max_steps = max_steps
        kpx_cfg = KheperaxConfig.get_default_for_map(map)
        laser_angles = jnp.linspace(-jnp.pi, jnp.pi, nb_lasers)
        robot = kpx_cfg.robot.replace(laser_angles=laser_angles)
        kpx_cfg.robot = robot
        self.env = KheperaxTask(kpx_cfg)
        if interface=="se":
            self.interface = KheperaxInterfaceSE(nb_lasers=nb_lasers,
                                                 max_neuron_force=max_neuron_force)
        elif interface=="direct":
            self.interface = KheperaxDirectInterface()

    #-------------------------------------------------------------------
    def eval(self, policy_prms: PyTree, key: jax.Array):
        
        final_state, infos, trace = self.rollout(policy_prms, key)
        fitness = infos["cum_rewards"]

        if self.descriptor=="xy":
            descriptor = jnp.asarray([final_state.robot.posture.x, final_state.robot.posture.y])
        else:
            raise ValueError

        return fitness, descriptor, None
    #-------------------------------------------------------------------
    def rollout(self, policy_prms, key):
        with_trace = False

        policy = self.prms_to_policy(policy_prms)
        
        key_rollout, key_init_policy, key_init_env, key_init_interface = jr.split(key, 4)
        policy_state = policy.init(key_init_policy)
        env_state = self.env.reset(key_init_env)
        interface_state = self.interface.init(policy_state, key_init_interface)
        
        def _step(carry, key):
            env_state, policy_state, info = carry

            key_encode, key_decode, key_policy, key_env = jr.split(key, 4)
            x = self.interface.encode(env_state.obs, interface_state, key_encode) #type:ignore   
            policy_state = policy(x, policy_state, key_policy)
            action = self.interface.decode(policy_state, interface_state, key_decode) #type:ignore

            env_state = self.env.step(env_state, action)

            info["cum_rewards"] = info["cum_rewards"] + env_state.reward
            info["steps"] = info["steps"] + 1

            trace = env_state if with_trace else None

            return (env_state, policy_state, info), trace

        infos = {"cum_rewards": 0.0, "steps": 0}
        (env_state, policy_state, infos), trace = jax.lax.scan(
            _step, (env_state, policy_state, infos),
            jr.split(key_rollout, self.max_steps)
        )

        return env_state, infos, trace


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    interface = KheperaxInterfaceSE()

    class Network(PyTreeNode):
        x: jax.Array
        s: jax.Array
        m: jax.Array
        mask: jax.Array

    x = jnp.reshape(jnp.mgrid[-10:10,-10:10]/10., (2,-1)).T
    N = x.shape[0]
    s = jnp.ones((N,1))
    m = jnp.zeros(N)
    mask = jnp.ones(N, dtype=bool)
    net = Network(x,s,m, mask)

    st = interface.init(net, jr.key(0))

    obs = jnp.zeros(16).at[7].set(1.0)

    i = interface.encode(obs, st, jr.key(1))

    plt.scatter(*x.T, c=i)
    plt.colorbar()
    plt.show()






