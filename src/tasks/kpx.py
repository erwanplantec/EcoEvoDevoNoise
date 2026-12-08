from jax.flatten_util import ravel_pytree
from ..policy import Policy
from .core import *

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from kheperax.tasks.main import KheperaxTask, KheperaxConfig
from kheperax.tasks.target import TargetKheperaxTask, TargetKheperaxConfig
from kheperax.tasks.quad import make_quad_config
from kheperax.envs.maze_maps import register_target_maze
from kheperax.simu.geoms import Pos, Segment
from flax.struct import PyTreeNode

register_target_maze(
     name = "empty",
     segments = [Segment(p1=Pos(1.,.0), p2=Pos(1.0, 1.0))],
     target_pos = (0.9,0.9),
     target_radius = 0.05
 )

register_target_maze(
     name = "empty_corner",
     segments = [Segment(p1=Pos(1.,.0), p2=Pos(1.0, 1.0))],
     target_pos = (1.0, 1.0),
     target_radius = 0.05
 )

register_target_maze(
     name = "door_locked",
     segments = [Segment(Pos(0.5, -0.1), Pos(0.5, 1.1))],
     target_pos = (0.9,0.9),
     target_radius = 0.05
 )

register_target_maze(
     name = "door_small",
     segments = [Segment(Pos(0.5, -.1), Pos(0.5, 0.4)),
                 Segment(Pos(0.5, 0.6), Pos(0.5, 1.1))],
     target_pos = (0.9,0.9),
     target_radius = 0.05
 )

register_target_maze(
     name = "door_large",
     segments = [Segment(Pos(0.5, -1.1), Pos(0.5, 0.2)),
                 Segment(Pos(0.5, 0.8), Pos(0.5, 1.1))],
     target_pos = (0.9,0.9),
     target_radius = 0.05
 )

register_target_maze(
     name = "door_xsmall",
     segments = [Segment(Pos(0.5, -.1), Pos(0.5, 0.475)),
                 Segment(Pos(0.5, 0.525), Pos(0.5, 1.1))],
     target_pos = (0.9,0.9),
     target_radius = 0.05
 )

def _make_multi_door_segments(k: int, door_half_width: float = 0.025) -> list:
    """k vertical walls evenly spaced in [0,1], each with an xsmall door at y=0.5."""
    segments = []
    for i in range(1, k + 1):
        x = i / (k + 1)
        segments.append(Segment(Pos(x, -0.1), Pos(x, 0.5 - door_half_width)))
        segments.append(Segment(Pos(x, 0.5 + door_half_width), Pos(x, 1.1)))
    return segments

for _k in range(2, 7):
    register_target_maze(
        name=f"multi_door_{_k}",
        segments=_make_multi_door_segments(_k),
        target_pos=(0.9, 0.9),
        target_radius=0.05,
    )

class KheperaxInterfaceState(PyTreeNode):
    #-------------------------------------------------------------------
    on_left_motor: jax.Array
    on_right_motor: jax.Array
    sensor_index: jax.Array
    #-------------------------------------------------------------------

class KheperaxInterfaceSE(Interface):
    #-------------------------------------------------------------------
    def __init__(self, laser_angles: jax.Array, max_neuron_force: float=1.0, wheel_speed_gain: float=1.0, 
                 max_speed: float=10.0, max_distance_to_motor: float=0.2):
        self.laser_angles = laser_angles
        self.max_neuron_force = max_neuron_force
        self.wheel_speed_gain = wheel_speed_gain
        self.max_speed = max_speed 
        self.max_distance_to_motor = max_distance_to_motor
    #-------------------------------------------------------------------
    def init(self, network_state: NetworkState, key: jax.Array)->KheperaxInterfaceState:
        # sensor part
        is_sensor = network_state.s[:,0] > 0.5
        laser_angles = self.laser_angles
        nb_lasers = len(laser_angles)
        neuron_pos = network_state.x
        # compute neuron angles based on their 2D position
        neuron_angles = jnp.arctan2(neuron_pos[:, 0], neuron_pos[:, 1])

        # find closest laser for each sensor neuron
        angle_diffs = jnp.abs(neuron_angles[:, None] - laser_angles[None, :])
        # handle wraparound at -pi/pi boundary
        angle_diffs = jnp.minimum(angle_diffs, 2*jnp.pi - angle_diffs)
        sensor_index = jnp.argmin(angle_diffs, axis=1)
        sensor_index = jnp.where(is_sensor, sensor_index, nb_lasers)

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
        laser_values = obs[:len(self.laser_angles)]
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
        action = jnp.array([left_wheel_speed, right_wheel_speed])
        return action
    #-------------------------------------------------------------------


class KheperaxDirectInterface(Interface):
    def __init__(self, nb_lasers: int=16):
        self.nb_inputs = nb_lasers+2
    def init(self, network_state: NetworkState, key: jax.Array) -> State:
        return jnp.zeros_like(network_state.v)
    def encode(self, obs: Obs, state: State, key: jax.Array) -> Input:
        return state.at[:self.nb_inputs].set(obs)
    def decode(self, network_state: NetworkState, state: State, key: jax.Array) -> Action:
        return network_state.v[-2:]


type Policy = PyTree


class KheperaxQDTask(Task):
    #-------------------------------------------------------------------
    def __init__(self, prms_to_policy: Callable, interface: str="direct", fitness: str="energy",
                 map: str="standard", descriptor: str="xy", max_steps: int=500,
                 nb_lasers: int=16, lasers_topo: str="around", max_neuron_force: float=1.0,
                 make_quad: bool=False, max_x: float=1.0, max_y: float=1.0, action_noise: float=0.0,
                 sigma_init: float=0.0, fitness_noise: float=0.0, wall_death: bool=False,
                 wall_descriptor: tuple[float, float]=(0.0, 0.0)) -> None:
        """wall_death: a robot that touches a wall at the end of the rollout is dead: fitness -inf (never added to a
        repertoire) and descriptor `wall_descriptor` (descriptor space; the default corner (0, 0) is out of reach of a
        robot that touches no wall). In kheperax a robot that touches a wall stays stuck there until the end, so
        this is the same as touching a wall at any time. Default (False): the current behaviour."""

        assert descriptor in ["xy",]
        assert interface in ["se", "direct"]

        super().__init__(prms_to_policy)
        self.descriptor = descriptor
        self.max_steps = max_steps
        self.fitness = fitness
        self.make_quad = make_quad
        self.descriptor_bounds = jnp.asarray([max_x, max_y])
        self.sigma_init = sigma_init
        self.fitness_noise = fitness_noise
        self.wall_death = wall_death
        self.wall_descriptor = jnp.asarray(wall_descriptor, dtype=float)

        if fitness=="target":
            cfg_cls = TargetKheperaxConfig
            env_cls = TargetKheperaxTask
        else:
            cfg_cls = KheperaxConfig
            env_cls = KheperaxTask

        kpx_cfg = cfg_cls.get_default_for_map(map)
        kpx_cfg.std_noise_wheel_velocities = action_noise
        
        if lasers_topo=="around":
            laser_angles = jnp.linspace(-jnp.pi, jnp.pi, nb_lasers)
        elif lasers_topo=="front":
            laser_angles = jnp.linspace(-jnp.pi/2, jnp.pi/2, nb_lasers)
        else:
            raise ValueError(f"no such topo for lasers: {lasers_topo}")
        
        robot = kpx_cfg.robot.replace(laser_angles=laser_angles)
        
        kpx_cfg.robot = robot
        
        if make_quad:
            kpx_cfg = make_quad_config(kpx_cfg)
        
        self.env = env_cls(kpx_cfg) #type:ignore
        
        if interface=="se":
            self.interface = KheperaxInterfaceSE(laser_angles=laser_angles,
                                                 max_neuron_force=max_neuron_force)
        elif interface=="direct":
            self.interface = KheperaxDirectInterface(nb_lasers=nb_lasers)

    #-------------------------------------------------------------------
    @property
    def start_descriptor(self) -> tuple[float, float]:
        """Start position of the robot in descriptor space: (0.15, 0.15), or (0.5, 0.5) with `make_quad`
        (the robot then starts at (0, 0), the center of the maze)."""
        posture = self.env.kheperax_config.robot.posture
        x, y = float(posture.x), float(posture.y)
        return ((x + 1.0) * 0.5, (y + 1.0) * 0.5) if self.make_quad else (x, y)
    #-------------------------------------------------------------------
    def eval(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree|None=None):
        
        key_rollout, key_aux, key_noise = jr.split(key, 3)
        final_state, infos, trace = self.rollout(policy_prms, key_rollout, outer_infos)
        if self.fitness=="energy":
            fitness = infos["cum_rewards"]
        elif self.fitness=="target":
            fitness = final_state.reward
        elif self.fitness=="rand_normal":
            fitness = jr.normal(key_aux)
        elif self.fitness=="rand_lognormal":
            fitness = jr.lognormal(key_aux, sigma=1.0)
        elif self.fitness=="flat":
            fitness = jnp.zeros(())
        elif self.fitness=="genotype":
            flat_genotype, _ = ravel_pytree(policy_prms)
            fitness = jnp.exp(-jnp.linalg.norm(flat_genotype))
        elif self.fitness=="corner":
            pos = jnp.asarray([final_state.robot.posture.x, final_state.robot.posture.y])
            fitness = -jnp.linalg.norm(pos - jnp.asarray([1.0, 1.0]))
        else:
            raise ValueError
        assert isinstance(fitness, jax.Array)
        fitness = fitness + jr.normal(key_noise) * self.fitness_noise

        if self.descriptor=="xy":
            descriptor = jnp.asarray([final_state.robot.posture.x, final_state.robot.posture.y])
            if self.make_quad:
                descriptor = (descriptor + 1.0) * 0.5
            descriptor = jnp.minimum(descriptor, self.descriptor_bounds)
        else:
            raise ValueError

        if self.wall_death:
            dead = final_state.robot.collides(final_state.maze)
            fitness = jnp.where(dead, -jnp.inf, fitness)
            descriptor = jnp.where(dead, self.wall_descriptor, descriptor)

        return fitness, descriptor, infos
    #-------------------------------------------------------------------
    def rollout(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree):
        with_trace = False

        policy = self.prms_to_policy(policy_prms)
        
        key_rollout, key_init_policy, key_init_env, key_init_head, key_init_interface = jr.split(key, 5)
        init_policy_state = policy.init(key_init_policy, outer_infos)
        env_state = self.env.reset(key_init_env)
        heading = env_state.robot.posture.angle + jr.uniform(key_init_head, (), minval=-self.sigma_init, maxval=self.sigma_init)
        env_state = eqx.tree_at(lambda s: s.robot.posture.angle, env_state, heading)
        interface_state = self.interface.init(init_policy_state, key_init_interface)
        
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
            _step, (env_state, init_policy_state, infos),
            jr.split(key_rollout, self.max_steps)
        )

        infos["phenotype"] = init_policy_state

        return env_state, infos, trace







