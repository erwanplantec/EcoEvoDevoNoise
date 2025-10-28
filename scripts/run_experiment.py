from typing import Callable
from jax.flatten_util import ravel_pytree
from qdax.core.emitters.emitter import Repertoire
import wandb
from wandb.util import generate_id
import yaml
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from src.qd import REPERTOIRES, MUTATIONS
from src.policy import POLICIES
from src.tasks import Task, TASKS
from src.log import WandbLogger
from src.train import make_train_fn, default_metrics

from kheperax.tasks.main import KheperaxConfig, KheperaxTask

from train import default_metrics


def get_kwargs(cfg: dict)->dict:
	return {k:v for k, v in cfg.items() if k!="which"}

def make_algo(cfg: dict):
	
	repertoire_cls = REPERTOIRES.get(cfg["repertoire"]["which"], None); assert repertoire_cls is not None
	repertoire = repertoire_cls(**get_kwargs(cfg["repertoire"]))
	
	mutation_cls = MUTATIONS.get(cfg["mutation"]["which"]); assert mutation_cls is not None
	mutation_fn = mutation_cls(**get_kwargs(cfg["mutation"]))

	return repertoire, mutation_fn

def make_policy(cfg: dict):
	
	policy_cls = POLICIES.get(cfg["policy"]["which"], None); assert policy_cls is not None
	policy = policy_cls(**get_kwargs(cfg["policy"]))

	policy_prms = eqx.filter(policy, eqx.is_array)
	flat_prms, shaper = ravel_pytree(policy_prms)
	policy_fctry = lambda key: shaper(jr.normal(key, flat_prms.shape))

	return policy, policy_fctry

def make_task(cfg, policy)->Task:
	task_cls = TASKS.get(cfg["task"]["which"]); assert task_cls is not None
	task = task_cls(**get_kwargs(cfg["task"]))
	return task
	

def run(args):

	cfg_filename = f"configs/{args.cfg_file}.yml"
	with open(cfg_filename, "r") as f:
		cfg = yaml.safe_load(f)
	print(cfg)

	if args.log:
		logger = WandbLogger(args.project)
		group = generate_id() 
	else: 
		logger = None
		group = None

	# 1. define repertoire and mutation function
	repertoire, mutation_fn = make_algo(cfg)

	# 2. define policy
	policy, policy_fctry= make_policy(cfg)

	# 3, make evaluation function
	task = make_task(cfg, policy)

	train_fn = make_train_fn(repertoire,
	                         mutation_fn,
	                         task, 
	                         policy_fctry,
	                         N=cfg["N"],
	                         K=cfg["K"],
	                         metrics_fn=default_metrics,
	                         logger=logger, 
	                         train_steps=cfg["train_steps"])

	KEY = jr.key(args.seed)
	keys = jr.split(KEY, args.reps)
	for r in range(args.reps):
		key = keys[r]
		
		if args.log:
			assert logger is not None
			cfg["key_data"] = jr.key_data(key)
			logger.init(cfg, group=group)

		jax.block_until_ready(train_fn(key))

		if args.log:
			assert logger is not None
			logger.finish()


if __name__ == '__main__':
	import argparse

	parser = argparse.ArgumentParser()
	parser.add_argument("cfg_file")
	parser.add_argument("-l", "--log", default=1, type=int)
	parser.add_argument("-p", "--project", default="ednn", type=str)
	parser.add_argument("-n", "--name", default="", type=str)
	parser.add_argument("-r", "--reps", default=1, type=int)
	parser.add_argument("-s", "--seed", default=0, type=int)

	args = parser.parse_args()	
	run(args)