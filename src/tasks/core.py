from abc import ABC, abstractmethod
from os import sep
from typing import Callable
import jax
from jaxtyping import PyTree

from ..policy import Policy

type Obs=PyTree
type Input=PyTree
type NetworkState=PyTree
type State=PyTree
type Action=PyTree


class Interface(ABC):
    #-------------------------------------------------------------------
    @abstractmethod
    def init(self, network_state: NetworkState, key: jax.Array)->State:
        raise NotImplementedError()
    #-------------------------------------------------------------------
    @abstractmethod
    def encode(self, obs: Obs, state: State, key: jax.Array)->Input:
        raise NotImplementedError()
    #-------------------------------------------------------------------
    @abstractmethod
    def decode(self, network_state: NetworkState, state: State, key: jax.Array)->Action:
        raise NotImplementedError()
    #-------------------------------------------------------------------


class Task(ABC):
    # ---
    def __init__(self, prms_to_policy: Callable[[PyTree], Policy]) -> None:
        self.prms_to_policy = prms_to_policy
    # ---
    @abstractmethod
    def eval(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree)->tuple[jax.Array, jax.Array, PyTree|None]:
        raise NotImplementedError
    # ---



