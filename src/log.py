from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree
import wandb
from jax.experimental import io_callback
from typing import Callable

def _wandb_clbk(data, **kwargs):
	wandb.log(data, **kwargs)
	return jnp.zeros(())

class WandbLogger:

	def __init__(self, eval_fn: Callable, project_name: str,
	             evaluation_frequency: int=1):
		self.project_name = project_name
		self.eval_fn = eval_fn
		self.evaluation_frequency = evaluation_frequency

	def init(self, config, **kwargs):
		wandb.init(project=self.project_name, config=config, **kwargs)

	def log(self, metrics, state,  key):
		log_clbk = lambda data: io_callback(_wandb_clbk, jnp.zeros(()), data)
		def eval_and_log(state, key):
			eval_data = self.eval_fn(state, key)
			return log_clbk({**metrics, **eval_data})
		jax.lax.cond(((state.steps-1)%self.evaluation_frequency)==0,
		             lambda s, k: eval_and_log(s, k),
		             lambda s, k: log_clbk({**metrics}),
		             state, key)

	def finish(self, *args, **kwargs):
		wandb.finish()




