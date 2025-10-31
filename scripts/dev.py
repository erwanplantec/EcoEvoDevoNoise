import jax
import jax.random as jr
import jax.numpy as jnp
import equinox as eqx
import matplotlib.pyplot as plt
import wandb

from src.policy import RANDPolicy, make_prms_to_policy_fn
from src.tasks import KheperaxQDTask, TopologyTask, SimpleTask
from src.qd import SpecializationRepertoire, ContinuousMutation, make_train_fn, spe_me_metrics, compute_cvt_centroids
from src.log import WandbLogger
from src.plot import plot_repertoire


rand_kwargs = dict(regulatory_genes=16, synaptic_proteins=16, dev_iters=400, 
                             max_neurons=64, )

policy = RANDPolicy(key=jr.key(0), **rand_kwargs)
prms_to_policy = make_prms_to_policy_fn(policy)
fctry = lambda key: eqx.filter(RANDPolicy(key=key, **rand_kwargs), eqx.is_array)

logger = WandbLogger("eedn_dev")

#task = KheperaxQDTask(prms_to_policy)
#task = TopologyTask(prms_to_policy, "uniform", ["left_neurons", "right_neurons"])
task = SimpleTask(prms_to_policy)

repertoire_cls = SpecializationRepertoire

mutation_fn = ContinuousMutation(0.03, 1.0)

centroids = compute_cvt_centroids(2, 10_000, 4096, 0.0, 1.0, key=jr.key(0))

logger.init(rand_kwargs)

train_fn = make_train_fn(repertoire_cls, mutation_fn, task, fctry, 512, 4, 2048, spe_me_metrics, centroids, return_trace=False, logger=logger)

final_state, _ = jax.block_until_ready(train_fn(jr.key(10101)))

fig, ax = plt.subplots()
plot_repertoire(final_state.repertoire, ax=ax)
wandb.log({"repertoire_fitness": wandb.Image(fig)})

fig, ax = plt.subplots()
plot_repertoire(final_state.repertoire, ax=ax, color_attr="spe_scores")
wandb.log({"repertoire_spe": wandb.Image(fig)})

logger.finish()