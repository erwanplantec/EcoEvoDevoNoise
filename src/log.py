from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree
import wandb
from jax.experimental import io_callback

class Logger(ABC):
	@abstractmethod
	def init(self, *args, **kwargs):
		raise NotImplementedError()
	@abstractmethod
	def log(self, data: PyTree):
		raise NotImplementedError()
	@abstractmethod
	def finish(self, *args, **kwargs):
		raise NotImplementedError()

def _wandb_clbk(data, **kwargs):
	wandb.log(data, **kwargs)
	return jnp.zeros(())

class WandbLogger(Logger):

	def __init__(self, project_name: str):
		self.project_name = project_name

	def init(self, config, **kwargs):
		wandb.init(project=self.project_name, config=config, **kwargs)

	def log(self, data, **kwargs):
		io_callback(_wandb_clbk, jnp.zeros(()), data, **kwargs,)

	def finish(self, *args, **kwargs):
		wandb.finish()




